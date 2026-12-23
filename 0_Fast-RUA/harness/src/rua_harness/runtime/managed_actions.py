"""Route model-selected public RGB actions, preserving the baseline worker path."""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from typing import NamedTuple

from ..kernel.host import CallFailed, Stop
from ..robot.results import Grip, Move, Thing
from ..xpl.object_tools import ObjectTools
from ..xpl.scene_review import _finite, _free
from .completion import CompletionManager
from .context_manager import TaskProgressManager
from .context_manager.object_memory import common_support_goal
from .context_manager.progress_guard import ProgressGuard, same_outline
from .context_manager.task_progress import _current_objects, _id
from .decision_loop import DecisionLoopDetector, ObservationWindow
from .task_constraints import task_constraints
from .tool_feedback import DISTINCT_TARGETS, correction


_MOTIONS = ("contact", "articulation", "free_space")
_PICKS = ("pick_object", "pick_and_place")
_CONTACT_TOOLS = frozenset({"contact_move", "align_and_insert"})
_WORKER_ACTION = {"rim_pick": "pick_object", "place": "place_object", "side_view": "inspect_object",
                  "measure": "measure_object"}


class _Hand(NamedTuple):
    saved: bool
    source: int | None
    status: str
    opening: bool
    holding: bool | None
    has_payload: bool

    @property
    def free(self):
        return not self.saved and self.holding is False

    @property
    def movable(self):
        return self.saved and not self.opening and self.holding is True


def _worker_arguments(name, args, kwargs):
    """Match the public proxy's positional arguments to object-tool fields."""
    def identifier(index):
        return getattr(args[index], "id", None) if len(args) > index else None

    if name == "measure":
        return {"object_id": identifier(0)}
    if args and name == "side_view":
        return {"arm": args[0], "object_id": identifier(1)}
    if name in (*_PICKS, "rim_pick"):
        source = args[1] if len(args) > 1 else kwargs.get("source")
        dest = args[2] if len(args) > 2 else kwargs.get("destination")
        # Mask IDs are local to a camera frame, unlike measured Thing IDs.
        return dict(arm=args[0] if args else kwargs.get("arm"),
                    source_id=source.id if isinstance(source, Thing) else None,
                    destination_id=dest.id if isinstance(dest, Thing) else None,
                    relation=kwargs.get("relation", "on"), orientation=kwargs.get("orientation", "auto"),
                    lift_height_m=kwargs.get("lift_height_m"),
                    grasp_mode="rim" if name == "rim_pick" else kwargs.get("grasp_mode", "auto"))
    return {}


class ManagedActions:
    def __init__(self, session, dispatch, counts, event, *, context=None):
        self.session = session
        self.counts = counts
        self.event = event
        self.loop = DecisionLoopDetector()
        self.observations = ObservationWindow()
        self.progress = context.progress if context is not None else TaskProgressManager()
        self.memory = self.progress.memory
        self.memory.enabled = common_support_goal(getattr(session, "instruction", None))
        self.guard = ProgressGuard(task_constraints(getattr(session, "instruction", None)))
        self.robot = context.robot if context is not None else None
        self._dispatch = dispatch
        self.completion = CompletionManager(session, self._counted, event)
        # The worker and function calls share query history and ambiguous IDs.
        self.api = getattr(session, "object_tools", None)
        if isinstance(self.api, ObjectTools):
            self.api.dispatch = self._counted
        else:
            self.api = ObjectTools(session, self._counted)
        self.session.scene_review = self.api.review
        self.functions = self.api.schemas()
        self.active_tools = self.functions
        self.motion = None
        self._cell_attempts = Counter()
        self._searched = ()
        self._cell_evidence = set()
        self.protocol_hint = ""
        self.last_picture = None
        self.last_measurement = None
        self._hand_reading = None
        self._relation_verified = None

    @property
    def missing_ids(self):
        """Include perception misses from both worker calls and object tools."""
        missing = self.api.review.missing_ids
        if self.robot is not None:
            missing = missing | self.robot.missing_ids
        return missing

    def _counted(self, name, args, kwargs):
        self.counts[name] = self.counts.get(name, 0) + 1
        return self._dispatch(name, args, kwargs)

    @contextmanager
    def python_scope(self, motion=None):
        """Only this cell may use the requested special motion primitives."""
        if motion is not None and motion not in _MOTIONS:
            raise ValueError("Invalid special motion.")
        self.motion = motion
        try:
            yield
        finally:
            self.motion = None
            self._cell_attempts.clear()
            self._cell_evidence.clear()

    def worker_dispatch(self, name, args, kwargs):
        """Check actual worker requests, including aliases and saved Python functions."""
        if name in (*_PICKS, "rim_pick", "place"):
            source = None if name == "place" else (args[1] if len(args) > 1 else kwargs.get("source"))
            index = 1 if name == "place" else 2
            destination = args[index] if len(args) > index else kwargs.get("destination")
            unavailable = self.missing_ids | self.api.review.ambiguous
            if any(isinstance(o, Thing) and (not o.found or o.id in unavailable)
                   for o in (source, destination)):
                raise CallFailed("NotFound", "Reacquire missing objects with find_objects before moving.")
            if same_outline(source, destination):
                raise CallFailed("NotExecuted", DISTINCT_TARGETS)
        if self.memory.enabled:
            # Python can retain stale objects and issue multiple moves before
            # feedback. Do not let it bypass a pending review or a live enum.
            if name in (*_PICKS, "rim_pick"):
                if destination is None:
                    raise CallFailed("NotExecuted", "Supply the destination for this transfer before grasping. "
                                     "Use pick_and_place with source_id, destination_id and arm=auto.")
            release = getattr(self.session.manipulation, "last_release", None)
            pending_review = release is not None and release is not self.api.review.release
            if self.memory.active or pending_review:
                if (name in (*_PICKS, "rim_pick", "place", "side_view", "gripper")
                        or name == "goto" and kwargs.get("dry_run") is not True):
                    raise CallFailed("NotExecuted", "Use the listed object tools with current group IDs.")
        if name == "place":
            if not self.session.manipulation.carries:
                raise CallFailed("NotExecuted", "No saved grasp to place. Review the scene and task.")
            arm = args[0] if args else kwargs.get("arm")
            hand = self._hands().get(arm) if isinstance(arm, str) else None
            if not hand or not hand.movable:
                raise CallFailed("NotExecuted", "Place requires an arm with a confirmed saved grasp.")
        action = _WORKER_ACTION.get(name, name)
        if "relation" in kwargs and not self._relation_allowed(action, kwargs["relation"]):
            raise CallFailed("NotExecuted", "Choose a listed placement relation for the current task.")
        if action in self.paused:
            raise CallFailed("NotExecuted", "Repeated decision paused. Use a different view or search.")
        if name == "home":
            raise CallFailed("NotExecuted", "Use recover with arm and action=home for an empty arm after the task.")
        if self.motion is None and (name == "gripper" or name == "goto" and kwargs.get("dry_run") is not True):
            raise CallFailed("NotExecuted", f"{name} was refused. Use pick_and_place or pick_object with "
                             "grasp_mode, place_object when holding, or recover to open an empty hand. "
                             "Only special motions take a motion parameter alongside code.")
        fields = _worker_arguments(name, args, kwargs)
        if reason := self.guard.reject(action, fields):
            raise CallFailed("NotExecuted", reason)
        if key := self.guard.attempt(action, fields):
            if self._cell_attempts[key] >= 2:
                raise CallFailed("NotExecuted", "Repeated request in one cell. Review the results first.")
            self._cell_attempts[key] += 1
        result = self._dispatch(name, args, kwargs)
        # A cell may legitimately repeat the same Python code to move along
        # a path. Count distinct reached poses, never code or camera steps.
        if self.motion and name == "goto" and isinstance(result, Move):
            if result.moved and result.ok and not result.dry_run and not kwargs.get("dry_run"):
                self._cell_evidence.add(("pose", result.arm, *(round(x, 3) for x in result.at),
                                         *(round(x) for x in result.angles)))
        elif self.motion and name == "gripper" and isinstance(result, Grip):
            if result.steps and not result.refused and not result.halt:
                self._cell_evidence.add(("hand", result.arm, round(result.opening, 2), result.holding))
        if name in ("find", "measure"):
            index, field = (1, "text") if name == "find" else (0, "target")
            query = args[index] if len(args) > index else kwargs.get(field)
            if isinstance(query, str) and query.strip():
                self.api.review.searched(query.strip())
        return result

    def _hands(self):
        """Use cached public feedback only. Never dispatch a sensor call while listing tools."""
        host = self.session.host
        carries = self.session.manipulation.carries
        if not isinstance(carries, dict):
            return {}
        arms = getattr(getattr(host, "rig", None), "arms", ("left", "right"))
        holding = getattr(getattr(host, "driver", None), "holding", None)
        hands = {}
        for arm in arms:
            carry = carries.get(arm)
            status = getattr(carry, "status", "holding") if carry is not None else "empty"
            # Offline schema builders only supply the saved carry.
            held = holding(arm) if callable(holding) else {"holding": True, "empty": False}.get(status)
            hands[arm] = _Hand(carry is not None, getattr(carry, "source", None), status,
                               bool(getattr(carry, "opening", False)), held,
                               getattr(carry, "payload", None) is not None)
        return hands

    def _grasp_frame(self, hands):
        snap = getattr(self.session.host, "snap", None)
        readings = getattr(snap, "arms", {})
        gaps = tuple(round(float(readings[a].gripper), 3) for a in hands if a in readings)
        return getattr(snap, "seq", None), getattr(snap, "step", None), tuple(hands.items()), gaps

    def _contact_arms(self, hands):
        read = getattr(self.session.host, "_state", None)
        if not callable(read):
            return []
        state = read().arms
        if not all(_free(state.get(arm)) for arm in hands):
            return []
        return [arm for arm in hands if min(state[arm].goal, state[arm].gripper) >= .98]

    def _limits(self):
        """Use the same live arm and ID restrictions for the schema and execution."""
        hands = self._hands()
        if not hands:
            return {}
        loads = [arm for arm, hand in hands.items() if not hand.free]
        movable = [arm for arm, hand in hands.items() if hand.movable]
        paused = self.loop.paused_grasps(self._grasp_frame(hands))
        checks = [arm for arm in loads or hands if arm not in paused]
        limits = {"verify_grasp": {"arm": checks}, "place_object": {"arm": movable}}
        contact = _CONTACT_TOOLS.intersection(item["function"]["name"] for item in self.functions)
        if contact:
            # An active group has its own protected support and source IDs.
            targets = [] if self.memory.active else sorted(_current_objects(
                self.session.host, self.api.review, self.session.manipulation, self.missing_ids))
            if "contact_move" in contact:
                free = self._contact_arms(hands) if targets and not loads else []
                limits["contact_move"] = {"arm": free, "target_id": targets}
            if "align_and_insert" in contact:
                ready = [arm for arm in movable if hands[arm].has_payload and not self.memory.enabled]
                limits["align_and_insert"] = {"arm": ready, "destination_id": targets}
        return limits

    @property
    def paused(self):
        return self._paused(self._limits())

    def _paused(self, limits):
        # Repeated wrist views are paused by target and arm in ProgressGuard.
        blocked = self.loop.blocked | (self.observations.paused - {"inspect_object"}) | self.guard.paused
        if self.memory.active:
            if self.session.manipulation.carries or not (self.memory.sources and self.memory.destination):
                blocked.update(_PICKS)
            if not self.memory.support_ids:
                blocked.add("verify_placement")
            if self.final_review:
                # No further manipulation until a new observation or an
                # explicit correction. Leave scene checks and partial exits.
                blocked.update(("verify_grasp", "recover", "inspect_object", "measure_object", "python"))
        if not self.session.manipulation.carries:
            blocked.add("place_object")
            if self.ordered_pair:
                # Use the transfer planner for a confirmed next pair. Preserve
                # sensing and recovery in case a measurement or path fails.
                blocked.update(("contact_move", "python", "verify_grasp"))
                if not self.memory.alternate:
                    blocked.add("pick_object")
        blocked.update(name for name, fields in limits.items() if not all(fields.values()))
        if self.loop.measure_paused:
            blocked.add("measure_object")
        return blocked

    def _relation_allowed(self, name, relation):
        if self.memory.enabled:
            return relation in (None, "on")
        return relation != "hang" or name == "verify_placement" or os.environ.get("RUA_ANYPLACE_ENABLED") == "1"

    def _group_tools(self, actions):
        # Fields with the same name can share references in the static schema.
        # Keep restrictions specific to this operation, frame and session.
        memory = self.memory
        for item in actions:
            fn = item["function"]
            name, params = fn["name"], fn["parameters"]
            props = params["properties"]
            if name in _PICKS and self.progress.visible_ids:
                props["destination_id"]["description"] = "Stationary support ID. Must differ from source_id."
            if "relation" in props:
                choices = props["relation"]["enum"]
                props["relation"]["enum"] = [v for v in choices if self._relation_allowed(name, v)]
                if props["relation"]["enum"] == ["on"]:
                    props["relation"]["description"] = "Use the top of the current support."
            if name == "verify_placement":
                if not memory.active:
                    props.pop("needs_correction", None)
                elif memory.support_ids:
                    props["destination_id"]["enum"] = list(memory.support_ids)
                    if self.final_review:
                        fn["description"] = "Reopen a reviewed group only if a visible error needs correction."
                        props["needs_correction"]["enum"] = [True]
                        params["required"].append("needs_correction")
            # The first transfer needs a complete path too, before any
            # release has established a particular common support.
            if memory.enabled and name == "pick_object":
                params["required"].append("destination_id")
                fn["description"] = ("Check the grasp and transfer to destination_id before lifting. "
                                     "Use arm=auto to consider both arms. Place separately after verification.")
            if not memory.active:
                continue
            if name in _PICKS and memory.sources and memory.destination:
                props["source_id"]["enum"] = list(memory.sources)
                props["destination_id"]["enum"] = [memory.destination]
                if memory.side:
                    props["arm"]["enum"] = ["auto", memory.side]
            if name == "inspect_object" and memory.sources and memory.rechecked and memory.destination:
                props["object_id"]["enum"] = list(memory.sources)
                if memory.side:
                    props["arm"]["enum"] = ["auto", memory.side]
            if name == "place_object" and self.session.manipulation.carries:
                if memory.destination:
                    props["destination_id"]["enum"] = [memory.destination]
                else:
                    # Omission uses the preflight goal saved in Carry. Never
                    # re-resolve an old support ID against another object.
                    props.pop("destination_id", None)
                    fn["description"] = "Place the held object at its saved goal."

    def tools(self, base):
        # Host checks the same block list even if a model ignores the advertised tools.
        actions = [deepcopy(item) for item in self.functions]
        self._group_tools(actions)
        limits = self._limits()
        for item in actions:
            fn = item["function"]
            for key, values in limits.get(fn["name"], {}).items():
                fn["parameters"]["properties"][key]["enum"] = list(values)
        carries = self.session.manipulation.carries
        if carries:
            priority = {"verify_grasp", "place_object", "align_and_insert", "recover"}
        elif self.review_due:
            priority = {"verify_placement"} if self.unfinished_group else {"finish"}
        elif self._search_required:
            priority = {"find_objects", "scan_scene", "measure_object"}
        elif self.transfer_ready:
            priority = {"pick_and_place"}
        elif self.loop.measure_paused:
            priority = {"scan_scene", "pick_and_place", "inspect_object", "pick_object", "recover"}
        elif self.loop.restricted:
            priority = {"scan_scene", "inspect_object", "measure_object", "find_objects", "observe_scene"}
        elif self.session.host._things():
            priority = {"pick_and_place", "inspect_object", "pick_object"}
        else:
            priority = {"find_objects", "scan_scene", "observe_scene"}
        paused = self._paused(limits)
        extra = deepcopy(base)
        for item in extra:
            function = item["function"]
            function["parameters"]["additionalProperties"] = False
            if function["name"] == "finish":
                function["description"] = ("End after checking the work. The executor handles required "
                                           "final opening and return only for empty hands.")
                status = function["parameters"]["properties"]["status"]
                if not self.unfinished_group:
                    status["enum"].insert(0, "complete")
                status["description"] = (("Group work remains. " if self.unfinished_group else
                                          "Use complete after verifying all requested work. ") +
                                         "Use stuck, no_budget or keep_partial if unable to continue.")
            if function["name"] == "python":
                function["description"] = "Fallback for calculations or special operations with robot, np and math."
                function["parameters"]["properties"]["motion"] = {
                    "type": "string", "enum": list(_MOTIONS),
                    "description": "Only for special goto or gripper motions in this cell, e.g. pushing or joints."}
        available = [f for f in actions + extra if f["function"]["name"] not in paused]
        self.active_tools = sorted(available, key=lambda f: f["function"]["name"] not in priority)
        return self.active_tools

    @property
    def unfinished_group(self):
        constraints = self.guard.constraints
        return ((constraints.order_requested and not constraints.color_order)
                or self.memory.order_conflict(constraints)
                or (self.memory.enabled and not self.final_review))

    @property
    def final_review(self):
        return self.memory.active and self.progress.group_reviewed and self.review_due

    @property
    def _search_required(self):
        return bool(self.missing_ids and not self.session.manipulation.carries
                    and self.memory.enabled and not self.memory.active
                    and len(self.progress.visible_ids) < max(self.guard.constraints.group_size,
                                                            len(self.guard.constraints.color_order), 2))

    @property
    def _missing_group_members(self):
        constraints = self.guard.constraints
        return self.memory.member_count < max(2, constraints.group_size, len(constraints.color_order))

    @property
    def stalled(self):
        if (not self.guard.should_stop or self.session.manipulation.carries
                or self.completion.requirements.handoff):
            return False
        # Manual pinches have no saved Carry. Preserve control on uncertain
        # contact as well as a confirmed load, even outside a transfer goal.
        host = self.session.host
        arms = getattr(getattr(host, "rig", None), "arms", ())
        holding = getattr(getattr(host, "driver", None), "holding", None)
        return all(callable(holding) and holding(arm) is False for arm in arms)

    def argument_error(self, name, args):
        if name == "finish" and isinstance(args, dict) and args.get("status") == "complete" and self.unfinished_group:
            return ("Invalid arguments: Group not verified. " + (self.review_hint or
                    "Check the remaining work and the latest observations before finishing."))
        if (self.memory.enabled and name in _PICKS and isinstance(args, dict)
                and args.get("destination_id") is None):
            return ("Invalid arguments: Missing destination_id. Check the complete transfer before grasping. "
                    "Use a measured support and arm=auto.")
        why = correction(name, args, self.active_tools)
        return "Invalid arguments: " + why if why else ""

    def resolve_name(self, name, raw):
        """Repair placeholder function tags only for unambiguous sensor queries.

        Never infer a motion, code, a terminal action or an omitted argument.
        Keep the original model output and an explicit repair event for auditing.
        """
        if name not in ("function", "functions"):
            return name
        try:
            args = json.loads(raw)
        except ValueError:
            return name
        # An object_id alone also fits auto-arm inspection. Placeholder tags
        # may only resolve to the original passive read, never move a wrist.
        matches = [n for n in self.api.matching_names(args) if n in {"find_objects", "measure_object"}]
        if len(matches) != 1 or matches[0] in self.paused:
            return name
        self.event(dict(kind="tool_name_resolved", original=name, resolved=matches[0]))
        return matches[0]

    @property
    def occluded(self):
        review = self.api.review
        return bool(review.occlusion and review.frame == (self.session.host.snap.seq, self.session.step))

    @property
    def review_due(self):
        if self.memory.enabled:
            snap = self.session.host.snap
            constraints = self.guard.constraints
            if (not self.memory.active or self._missing_group_members or self.memory.unresolved(self.missing_ids)
                    or (constraints.order_requested and not constraints.color_order)
                    or self.api.review.survey_frame != (snap.seq, snap.step)
                    or any(not hand.free for hand in self._hands().values())):
                return False
        return (self.progress.review_due and not self.session.manipulation.carries
                and not self.occluded and not self.completion.requirements.handoff)

    @property
    def review_hint(self):
        if self._search_required:
            return ("A required item may be hidden. Use find_objects with its last observed appearance or "
                    "the original category noun. If the view is blocked, use scan_scene. "
                    "Compare new detections with the last seen location before selecting a transfer.")
        if self.guard.constraints.order_requested and not self.guard.constraints.color_order:
            return "Required color order is unknown. Do not guess or claim completion."
        if self.memory.active and not self.session.manipulation.carries:
            if self.memory.order_conflict(self.guard.constraints):
                return ("The observed colors of the transferred items conflict with the required order. "
                        "Check the images and use verify_placement with needs_correction=true to repair it. "
                        "If you cannot correct the order, preserve partial work.")
            if self.review_due:
                if not self.progress.group_reviewed:
                    return ("All tracked items are at one site. Call verify_placement on the current support "
                            "and inspect the result before finishing.")
                return ("Final review received. Check the images for missing items, required order and stability. "
                        "If the goal is met, call finish with status=complete and summary now. "
                        "If the placement failed, use verify_placement with needs_correction=true.")
            if not self.memory.sources and not self.memory.carrying:
                return ("The group is not fully accounted for. Search for omitted objects or use scan_scene "
                        "to check the entire work area before verifying placement.")
        if not self.review_due:
            return ""
        return ("No separate candidates measured. Check for omitted objects and unresolved work in the "
                "latest views. If everything is stable and done, call <function=finish> with status=complete "
                "and summary. If something is missing, search or change viewpoint.")

    @property
    def transfer_ready(self):
        if (self.guard.constraints.keep_holding or self._search_required
                or (self.memory.active and not self.memory.destination)):
            return False
        return (not self.session.manipulation.carries and len(self.progress.visible_ids) >= 2
                and bool(self.progress.remaining_ids) and not self.occluded)

    @property
    def ordered_pair(self):
        if (not self.memory.enabled or not self.transfer_ready
                or not self.guard.constraints.color_order
                or any(not hand.free for hand in self._hands().values())):
            return None
        return self.progress.group_next_pair(self.session, self.api.review, self.guard.constraints,
                                             missing=self.missing_ids)

    @property
    def next_step(self):
        if (pair := self.ordered_pair) and any(t["function"]["name"] == "pick_and_place" for t in self.active_tools):
            source, support = pair
            return (f"Next ordered transfer from current evidence. Moving object source_id={source}. "
                    f"Stationary support destination_id={support}. Use pick_and_place and check the result.")
        return ""

    @property
    def transfer_hint(self):
        if self.ordered_pair and "pick_and_place" not in self.paused:
            return ("The next source and support are identified in the current observation. "
                    "Use pick_and_place with those IDs. Keep the bottom object on the table.")
        if self.transfer_ready and "pick_and_place" not in self.paused:
            return ("For a requested transfer with identified objects, use <function=pick_and_place> "
                    "with source_id, destination_id and arm=auto. It remeasures both. "
                    "Use the latest visible IDs. Do not remeasure an already checked support.")
        return ""

    @property
    def guidance(self):
        scene_hint = ""
        if self.loop.measure_paused and "scan_scene" not in self.paused:
            scene_hint = ("Same-frame measurement is paused. If an arm blocks the scene, use scan_scene. "
                          "Otherwise use the refreshed IDs or inspect an uncertain target with an empty wrist.")
        elif self.loop.measure_paused:
            scene_hint = "Measurement and scanning paused. Use the refreshed IDs or find_objects."
        grip_hint = ""
        hands = self._hands()
        if hands and (arms := self.loop.paused_grasps(self._grasp_frame(hands))):
            grip_hint = ("Same grasp feedback on " + ", ".join(sorted(arms)) +
                         ". Use the last reading. For uncertain contact use recover with action=inspect.")
        pair_hint = self.guard.transfer_hint(self.progress.visible_ids)
        if self.final_review:
            return self.protocol_hint
        if self.ordered_pair and not self.memory.alternate:
            return "\n".join(x for x in (self.protocol_hint, pair_hint) if x)
        return "\n".join(x for x in (self.protocol_hint, self.loop.hint, scene_hint, grip_hint, pair_hint,
                                     self.guard.hint) if x)

    def retry_message(self, text):
        # A malformed reply is never executed. Show a trusted schema for a
        # fresh decision and keep the generated argument values out of it.
        prefix = "No valid tool call received. No action was taken. Choose one listed tool."
        match = re.search(r"<function=([a-z_]{1,64})>", text)
        specs = {s["function"]["name"]: s["function"]["parameters"] for s in self.active_tools}
        if not match or match[1] not in specs or match[1] in self.paused:
            return prefix
        name = match[1]
        fields = ", ".join(specs[name]["required"]) or "none"
        return (f"{prefix} If still appropriate use <function={name}>. Required parameters: {fields}. "
                "Close each parameter once, then end with </function> and </tool_call>.")

    def run(self, name, args):
        self._hand_reading = None
        self._relation_verified = None
        try:
            if name == "place_object" and not self.session.manipulation.carries:
                raise CallFailed("NotExecuted", "No saved grasp to place. Review the scene and task.")
            if name == "measure_object" and self.loop.measure_paused:
                raise CallFailed("NotExecuted", "Measurement paused on this frame. Use the refreshed IDs "
                                 "or inspect_object to change viewpoint.")
            limits = self._limits()
            if name in self._paused(limits):
                if name == "verify_grasp":
                    raise CallFailed("NotExecuted", "Repeated check paused. Use recover with action=inspect.")
                if name in ("place_object", *_CONTACT_TOOLS):
                    raise CallFailed("NotExecuted", "Check the arm load and current measured IDs for this action.")
                raise CallFailed("NotExecuted", "Repeated decision paused. Inspect from a new view or change tool.")
            if error := self.argument_error(name, args):
                return error, error
            if "relation" in args and not self._relation_allowed(name, args["relation"]):
                raise CallFailed("NotExecuted", "Choose a listed placement relation for the current task.")
            for key, values in limits.get(name, {}).items():
                value = args.get(key) if key == "arm" else _id(args.get(key))
                if value not in values:
                    raise CallFailed("NotExecuted", f"Check the current {key} options before retrying.")
            if reason := self.guard.reject(name, args):
                raise CallFailed("NotExecuted", reason)
            if name in _PICKS:
                self.memory.select(_id(args.get("source_id")))
            answer = self.api.call(name, args)
            data = json.loads(answer)
            if name == "find_objects" and not data.get("unmeasured"):
                self._searched = tuple(o["object_id"] for o in data["objects"])
            if name == "verify_placement":
                self._relation_verified = data.get("relation_verified")
            if name == "verify_grasp":
                self._hand_reading = data.get("holding_estimate"), data.get("opening")
            if name == "contact_move" and data.get("status") == "motion_complete":
                # A new reached contact point is motion evidence, not proof of task success.
                at = data.get("stroke_at_m")
                if isinstance(at, list) and len(at) == 3 and all(map(_finite, at)):
                    self._hand_reading = tuple(round(x, 3) for x in at)
            error = None
            if data.get("status") == "unconfirmed_contact":
                error = "Unconfirmed contact. Check the load before moving."
            if name == "contact_move" and data.get("status") == "stopped":
                error = "Blocked: Contact stopped. Inspect the hand and target before retrying."
            if name in ("find_objects", "scan_scene") and not data["objects"]:
                error = "No measured instances. Inspect the image and change the search."
            return answer, error
        except CallFailed as exc:
            error = f"{exc.kind}: {exc}"
            return error, error
        except Stop as exc:
            return str(exc), None

    def feedback(self, name, args, error, turn, before, has_image):
        """A rejection can end a cell before its requested look() runs."""
        # Give the decoder concrete tags from the trusted schema. Do not infer an
        # action from an unknown verb, or copy raw arguments into the system text.
        self.protocol_hint = ""
        invalid = bool(error and error.startswith(("Invalid arguments: ", "Invalid call: ")))
        if invalid and error.startswith("Invalid arguments: "):
            self.protocol_hint = correction(name, args, self.active_tools) or "Send one tool with valid named parameters."
        elif invalid:
            self.protocol_hint = "Send exactly one listed tool per turn. The previous calls were not executed."
        progress = False
        if not error:
            if name in {*_PICKS, "place_object", "inspect_object", *_CONTACT_TOOLS}:
                progress = self.session.step != before
            elif name in {"find_objects", "measure_object", "verify_placement", "scan_scene"}:
                seq = self.session.host.snap.seq
                progress = seq != self.last_measurement
                self.last_measurement = seq
            elif name == "recover" and args.get("action") in ("open", "home", "release_here"):
                progress = self.session.step != before
        refreshed = None
        reason = None
        # Malformed calls are not failed sensor reads. They must never trigger
        # a wrist move, a search, or a release review.
        if not invalid and not self.session.over:
            host = self.session.host
            review = self.api.review
            self.loop.record_measurement(name, args, error, host.snap.seq, len(host._things()))
            release = self.session.manipulation.last_release
            if release is not None and release is not review.release:
                review.new_release(release)
                reason = "release"
            elif self.loop.needs_refresh:
                reason = "stalled measurements"
            if reason:
                try:
                    refreshed = review.refresh(self.api, reason, args.get("object_id"))
                    has_image = True
                except Stop:
                    return None
                if self.loop.needs_refresh:
                    self.loop.refreshed(host.snap.seq)
                self.last_measurement = host.snap.seq
        if error and not invalid and not has_image and not self.session.over:
            # Don't flood the window with duplicate views of a stationary arm.
            seq = self.session.host.snap.seq
            if seq != self.last_picture:
                try:
                    self._counted("look", ("all",), {"tile": True})
                    self.last_picture = seq
                except (CallFailed, Stop) as exc:
                    self.event(dict(kind="recovery_view_unavailable", error=str(exc)))
        if not self.session.over:
            review = self.api.review
            self.progress.update(name, args, error, self.session, review, missing=self.missing_ids,
                                 searched=self._searched if name == "find_objects" else (),
                                 relation_verified=self._relation_verified if name == "verify_placement" else None)
            self._searched = ()
            self._relation_verified = None
            evidence = set()
            if self.memory.active:
                evidence.update(self.memory.evidence)
            elif self.progress.visible_ids:
                evidence.update(self.guard.observations(self.session.host._things(), self.progress.visible_ids))
            if name == "python":
                evidence.update(self._cell_evidence)
            hands = self._hands()
            loads = tuple((arm, hand) for arm, hand in hands.items() if not hand.free)
            self.loop.record_grasp(name, args, error, self._grasp_frame(hands), self._hand_reading)
            if not error and self._hand_reading is not None and (
                    name == "verify_grasp" or (name == "contact_move" and progress)):
                evidence.add((name, args["arm"], *self._hand_reading))
            self._hand_reading = None
            self.guard.record(name, args, error, carrying=bool(loads), load_state=loads or None,
                              released=reason == "release", evidence=evidence,
                              checked=self.memory.rechecked if self.memory.active else self.progress.checked,
                              attempts=self._cell_attempts if name == "python" else ())
            if name in ("python", "verify_grasp", "contact_move"):
                progress = self.guard.stalled == 0
            if self.memory.active:
                self.event(dict(kind="group_progress", turn=turn, sources=self.memory.sources,
                                support_ids=self.memory.support_ids, destination=self.memory.destination,
                                rechecked=self.memory.rechecked, pending=self.memory.pending,
                                members=self.memory.member_count, reviewed=self.progress.group_reviewed,
                                ready_for_finish=not self.unfinished_group,
                                stalled=self.guard.stalled))
            self.observations.record(name, self.progress.visible_ids,
                                     frame=self.session.host.snap.seq,
                                     carrying=bool(self.session.manipulation.carries), occluded=self.occluded,
                                     checked=self.progress.checked, error=error, released=reason == "release")
        # A failed preflight for one target must not hide grasp tools for
        # other objects, wrists or modes. The guard checks these per attempt.
        if name not in _PICKS or not self.guard.attempt(name, args) or progress:
            self.loop.record(name, args, error, progress)
        if name in self.paused:
            self.protocol_hint = ""
        self.event(dict(kind="decision", turn=turn, name=name, error=error, step=self.session.step,
                        paused=sorted(self.paused), observation_pause=sorted(self.observations.paused),
                        stalled=self.guard.stalled, hint=self.guidance))
        return refreshed
